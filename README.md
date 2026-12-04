# Improving Image Segmentation in Low-Light Conditions Using Lightweight Image Enhancement Techniques

B.Tech CSE final-year project, GLA University, Mathura (session 2026–27).

_Group member and supervisor names will be added when the project is complete._

## What and why

Segmentation models label every pixel of a street image as road, car, person, sky and so on.
They are trained mostly on daytime photos, so they lose accuracy at night: contrast falls, object
edges fade and camera noise rises.

This project tests whether simple, fast image enhancement (gamma correction, histogram
equalization, CLAHE and combinations), applied **before** a pretrained model such as SegFormer,
can recover some of that accuracy **without retraining the model**. It also builds an adaptive
selector that picks the best enhancement for each image (including "do nothing"), and a web demo.

The full specification is in [docs/PID.md](docs/PID.md). Progress and decisions are in
[docs/PROGRESS.md](docs/PROGRESS.md).

## Research questions

| ID | Question |
|---|---|
| RQ1 | Does classical enhancement improve a daytime model's mIoU on **real** night images? |
| RQ2 | On **synthetically darkened** images, how much accuracy is lost at each darkness level, and how much does each method recover? |
| RQ3 | Which parameter values (gamma, CLAHE clip limit and tile size) work best? |
| RQ4 | Which object classes benefit most? |
| RQ5 | Are the methods fast enough for real-time use on a CPU? |
| RQ6 | Does a per-image adaptive selector beat the best single fixed method? |

Earlier research found that this kind of test-time enhancement often does **not** help on real
night images. A negative answer to RQ1 is a valid result and will be reported honestly.

## Pipeline

```mermaid
flowchart LR
    A[Night image, or daytime image darkened to level L0-L4] --> B[Enhancement: none / gamma / HE / CLAHE / gamma+CLAHE / adaptive gamma]
    B --> C[Pretrained segmentation model: SegFormer-B0 / B2 / Mask2Former]
    C --> D[Predicted mask]
    D --> E[Compare with ground truth: IoU, mIoU, Dice, pixel accuracy]
    E --> F[Tables, charts, statistics]
```

| Part | Choice |
|---|---|
| Real night data | ACDC night (tuning on train, 400 images; reporting on val, 106 images) |
| Controlled data | Cityscapes val (500 daytime images darkened to 5 known levels) |
| Models (inference only, never retrained) | SegFormer-B0 (main), SegFormer-B2, Mask2Former Swin-Tiny |
| Enhancement | Gamma, HE, CLAHE, Gamma + CLAHE, adaptive gamma, adaptive gamma + CLAHE, AGCWD (OpenCV) |
| Adaptive selector | Rule-based, and a small decision tree / random forest (scikit-learn) on 9 image features |
| Statistics | Paired bootstrap 95% confidence intervals, Wilcoxon signed-rank test |
| Demo | Streamlit web app |

## Where things run (everything heavy is in the cloud, all free)

| What | Where |
|---|---|
| Code editing, unit tests, linting | Laptop (VS Code, light Python environment, no PyTorch, no datasets) |
| Datasets | Your private Google Drive (only the parts we use) |
| Model downloads and every model run | Google Colab free GPU (Kaggle Notebooks as a free backup) |
| Results | Written to Google Drive during runs; small CSV/JSON summaries copied back into `results/` |

Free Colab sessions can disconnect. The experiment runner is **resumable**: it saves after each
step and skips finished work, so a dropped session loses at most a few minutes.

## Setup on the laptop (Windows PowerShell)

The laptop only needs the code and a small environment for tests. Keep the project **outside
OneDrive** and in a **short path** (for example `C:\Projects\lowlight-seg`). Windows limits paths
to 260 characters unless "long path support" is enabled, and long project paths can make
`pip install` fail with "No such file or directory".

1. Install **Python 3.12** from [python.org](https://www.python.org/downloads/) (tick
   "Add python.exe to PATH"), or run `winget install -e --id Python.Python.3.12`. Install
   [Git](https://git-scm.com/download/win).
2. Create and activate a virtual environment in the project folder:
   ```powershell
   cd C:\Projects\lowlight-seg
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   ```
   If PowerShell says running scripts is disabled, run this once and try again:
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
3. Install the light packages (no PyTorch) and the project itself:
   ```powershell
   pip install numpy==2.5.5 pyyaml==6.0.3 opencv-python-headless==5.1.0.95 pytest==9.2.0 ruff==0.17.5
   pip install scipy==1.18.1 scikit-learn==1.9.1 joblib==1.6.0 matplotlib==3.11.2 tqdm==4.70.1 Pillow==13.0.0 streamlit==1.67.0
   pip install -e . --no-deps
   ```
   The second line is needed for the statistics, the selector, the charts and the demo.
4. Check that everything works:
   ```powershell
   pytest
   ruff check .
   ```

**Linux / macOS:** the same steps, but create and activate the environment with
`python3.12 -m venv .venv && source .venv/bin/activate`.

The full package list (PyTorch, Transformers, OpenCV and so on) is in `requirements.txt` and is
installed automatically by the Colab notebook. You can also install it locally if you want to
run models on your own machine: install PyTorch from
[pytorch.org](https://pytorch.org/get-started/locally/) first, then `pip install -r requirements.txt`.

## Datasets

See [docs/DATA.md](docs/DATA.md) for how to register, download and store each dataset. Datasets
are licensed for non-commercial research only and are never committed to Git or shared publicly.

## How to run

Details of every experiment: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

**Everything in one go (recommended):** open `notebooks/colab_everything.ipynb` in
[Google Colab](https://colab.research.google.com) (File -> Open notebook -> GitHub, paste the
repository link), choose a T4 GPU runtime and press *Run all*. It gets the code from GitHub,
downloads the data into your Google Drive, checks the data and models, runs every experiment and
builds all tables and figures on Drive. Nothing runs on your own computer. If the free session
stops, press *Run all* again: finished work is skipped. The separate notebooks below do the same
steps one part at a time.

**Send the code to Colab:** commit your changes, then run
```powershell
.\scripts\pack_code.ps1
```
and upload the created `lowlight-code.zip` to `My Drive/lowlight-seg/code/`.

**Prepare and check the data (once):** upload `notebooks/colab_data_setup.ipynb` to
[Google Colab](https://colab.research.google.com) (File → Upload notebook) and run it. It ends with
the data check:
```
python -m lowlight.cli check-data --deep
```
which confirms ACDC night train 400 / val 106 and Cityscapes val 500, with a label for every image.

**Check the models (once):** run `notebooks/colab_model_check.ipynb` on a GPU runtime. It runs the
slow model tests and the Cityscapes sanity check (SegFormer-B0 should reach about 65% mIoU or more).

**Run all experiments:** run `notebooks/colab_run.ipynb` on a GPU runtime (E3 -> E1 -> E2 -> E4 ->
E5 -> E6 -> E7). Results go straight to your Drive and the run can be resumed after a disconnect.
Download `results_for_laptop.zip` from Drive, unzip it into `results/`, then build the report
assets on the laptop:
```powershell
python -m lowlight.cli report-assets
```
This writes every table (CSV + Markdown) and figure (PNG + PDF) to `results/report_assets/` and
refreshes the Results section below.

**Single commands** (any machine with PyTorch):
```powershell
python -m lowlight.cli enhance --input night.png --method clahe --out night_clahe.png
python -m lowlight.cli segment --input night.png --method gamma --model segformer_b0 --out mask.png --overlay overlay.png
python -m lowlight.cli run --config configs/experiments/e1_real_night.yaml --limit 20 --analyse
python -m lowlight.cli analyse --exp e1
```

**Try the whole pipeline on the laptop without PyTorch** with the built-in test model (its numbers
mean nothing; it only shows that every step works):
```powershell
python -m lowlight.cli run --config configs/experiments/e1_real_night.yaml --models dummy --results-root results_test --limit 20 --analyse
```

## Demo

**Live website (free, no login): https://lowlight-image-enhancement.streamlit.app**

A Streamlit web app with five pages:
- **Analyse a photo:** upload a night street photo and press **Analyse photo**; in automatic mode the selector picks the
  enhancement and the app shows before/after, the labels over the photo, a scene breakdown
  (road, vehicles, people, ...) and why that method was chosen. Compare mode runs several methods
  side by side (with a ground-truth mask it also reports mIoU and Dice). The **Our experiments**
  tab shows how the chosen method did in our tests with the same model, then every experiment.
- **Batch:** up to 50 photos at once (10 with Mask2Former). Every photo, summary charts and the
  report table are shown on the page; the CSV report and a ZIP of all outputs can be downloaded.
- **Research results:** every experiment (E1-E7, calibration, day vs night) as charts, read
  straight from the files in `results/`.
- **Home** and **About** (method, limits, privacy, licences).

- **With the real models, free:** run `notebooks/colab_demo.ipynb` in Colab. It prints a public link
  to the running app.
- **On a computer with PyTorch** (packages from `requirements.txt`):
  ```powershell
  python scripts/copy_samples.py --dataset acdc_night --split val --n 6   # optional sample images
  streamlit run app/streamlit_app.py
  ```
- **On the laptop without PyTorch:** `streamlit run app/streamlit_app.py`, then choose "Test model".
- **As a public website (free, Streamlit Community Cloud, CPU):** sign in at
  [share.streamlit.io](https://share.streamlit.io) with the GitHub account that owns this
  repository, then **Create app → Deploy a public app from GitHub**: repository
  `abhaykumardwivedi/Lowlight-image-enhancement`, branch `main`, main file
  `app/streamlit_app.py`, and an app URL of your choice. Under **Advanced settings** choose
  **Python 3.12** and add the secret `LOWLIGHT_HOSTED = "1"` (hides the test model). All three models
  are offered; only one is kept in memory at a time so they fit in the free memory. Packages
  come from `app/requirements.txt` (CPU PyTorch). The first build takes about 5-10 minutes;
  every push to `main` updates the app. A free app sleeps after 12 hours without visitors and
  wakes up when someone opens it.

Sample images come from the licensed datasets, so they are copied locally by
`scripts/copy_samples.py` and never stored in Git.

## Repository layout

```
configs/            YAML settings (defaults, darkness levels, experiments)
src/lowlight/       the Python package (config, labels, datasets, enhancement, models, metrics, ...)
tests/              pytest tests (run on the laptop; slow model tests run on Colab)
notebooks/          Colab notebooks for data download and experiment runs
scripts/            data checks, darkness calibration, report assets
app/                Streamlit web app (the live website)
docs/               specification, progress log, data guide, plain-English explanations for the viva
results/            CSV/JSON results (images and large files are not stored in Git)
.github/            automatic checks on every push (workflow) and the code owner
```

## Guardrails

The finished project is protected against accidental changes (details:
`docs/explanations/guardrails.md`):
- `tests/test_guardrails.py` fails if any committed file in `results/` or `configs/` is changed,
  removed or added, if a core method (enhancement, darkening, mIoU) gives different outputs, or if
  a core file is missing.
- Every push and pull request runs lint, formatting and all tests on GitHub (the **checks**
  workflow). Green tick = fine; red cross = look before using that version.
- After an **intended** change (for example new Colab results), run
  `python scripts/update_guardrails.py`, read the list it prints, and commit `tests/guard/` with
  the change.

**GitHub rules (set once by the owner, in the browser):** repository **Settings → Rules →
Rulesets → New ruleset → New branch ruleset**.
1. Ruleset **"Never delete main"**: Enforcement **Active**; Target branches → **Include default
   branch**; tick **Restrict deletions** and **Block force pushes**. Leave the bypass list empty,
   so this applies to everyone, owner included. Create.
2. Ruleset **"Reviewed changes"**: Enforcement **Active**; bypass list → **Add bypass →
   Repository admin**; Target branches → **Include default branch**; tick **Require a pull request
   before merging** (1 approval, **Require review from Code Owners**) and **Require status checks
   to pass** → add the check **tests**. Create. Collaborators then change `main` only through a
   pull request that passes the checks and that the owner approves.

## Results

<!-- RESULTS:START -->
_This section is generated by `python -m lowlight.cli report-assets`._

| Experiment | Status |
|---|---|
| E3 Parameter sweep (tuning split) | done (2026-12-03T08:26:36) |
| E1 Real-night baseline | done (2026-12-03T08:29:08) |
| E2 Controlled darkness | done (2026-12-03T23:06:56) |
| E4 Class-wise analysis | done (2026-12-03T23:07:19) |
| E5 Speed | done (2026-12-03T08:57:47) |
| E6 Adaptive selector | done (2026-12-03T08:59:37) |
| E7 Cross-dataset (stretch) | done (2026-12-03T23:08:32) |

**e1_segformer_b0**

| Method | Parameters | Images | mIoU (%) | 95% CI | Change vs none (points) | 95% CI of change | Significant | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| none | - | 300 | 24.1 | [22.3, 25.8] | - | - | - | - |
| gamma | gamma=0.8 | 300 | 24.2 | [22.3, 25.9] | +0.1 | [-0.3, 0.5] | no | 0.109 |
| he | - | 300 | 20.9 | [19.3, 22.3] | -3.2 | [-4.2, -2.2] | yes | 2.03e-12 |
| clahe | clip_limit=1, tile_grid=4 | 300 | 23.3 | [21.5, 25.0] | -0.8 | [-1.3, -0.3] | yes | 0.000827 |
| gamma_clahe | clip_limit=1, gamma=0.7, tile_grid=4 | 300 | 23.9 | [21.9, 25.5] | -0.3 | [-0.9, 0.4] | no | 0.817 |
| adaptive_gamma | max_gamma=1, min_gamma=0.25, target_mean=0.35 | 300 | 24.2 | [22.3, 25.9] | +0.1 | [-0.4, 0.6] | no | 0.131 |
| agcwd | alpha=0.25 | 300 | 23.1 | [21.3, 24.7] | -1.0 | [-1.4, -0.6] | yes | 2.2e-08 |

**e2_segformer_b0**

| Method | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| none | 65.2 | 59.9 | 47.9 | 40.4 | 30.4 |
| gamma | 66.0 | 60.6 | 47.9 | 41.5 | 31.0 |
| he | 62.8 | 54.5 | 41.7 | 32.0 | 21.9 |
| clahe | 64.7 | 58.7 | 45.8 | 38.7 | 27.3 |
| gamma_clahe | 65.3 | 60.3 | 47.5 | 40.9 | 29.2 |
| adaptive_gamma | 65.2 | 60.2 | 48.0 | 42.0 | 31.4 |

**e6_selector**

| Strategy | mIoU (%) | 95% CI | Change vs none (points) | 95% CI of change | Methods chosen |
|---|---|---|---|---|---|
| none (no enhancement) | 24.1 | [22.3, 25.8] | - | - | none: 300 |
| best fixed (gamma) | 24.2 | [22.3, 25.9] | +0.1 | [-0.3, 0.5] | gamma: 300 |
| rule-based selector | 23.8 | [21.8, 25.4] | -0.4 | [-1.0, 0.3] | none: 5, adaptive_gamma_clahe: 295 |
| learned: decision tree | 24.1 | [22.2, 25.8] | -0.0 | [-0.1, 0.1] | none: 284, adaptive_gamma: 16 |
| learned: random forest | 24.2 | [22.3, 25.8] | +0.1 | [-0.1, 0.2] | none: 263, clahe: 11, gamma_clahe: 1, adaptive_gamma: 25 |
| oracle (upper bound) | 25.3 | [23.3, 27.1] | +1.2 | [0.8, 1.6] | none: 57, gamma: 34, clahe: 48, gamma_clahe: 60, adaptive_gamma: 58, adaptive_gamma_clahe: 43 |

**e5_speed**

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

All tables and figures: `results/report_assets/` (see `RESULTS.md` there).
<!-- RESULTS:END -->

## Credits

- The idea extends [mraknar/low-light-coin-segmentation](https://github.com/mraknar/low-light-coin-segmentation),
  which compares gamma, CLAHE, HE and a combined method on coin images. No code was copied from it.
- Datasets: ACDC (Sakaridis et al., ICCV 2021), Cityscapes (Cordts et al., CVPR 2016),
  Dark Zurich (Sakaridis et al., 2020). Used under their non-commercial research licences and
  not included in this repository.
- Models: SegFormer (Xie et al., NeurIPS 2021) and Mask2Former (Cheng et al., CVPR 2022) via
  Hugging Face `transformers`.

The full reference list is in [docs/PID.md, Section 17](docs/PID.md).
