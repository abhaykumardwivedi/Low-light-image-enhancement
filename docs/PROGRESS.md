# Progress

## Current status (2026-12-04)
- **All code DONE** (M0-M7), all tests pass, ruff clean.
- **All seven experiments DONE on Colab (T4 GPU).** Night dataset NightCity-fine (fixed seeded subset of 300 images per split; ACDC and Cityscapes accounts never arrived, D57). E3, E1, E5, E6 on 2026-12-03 (code `56fb967`); darkness calibration, KITTI daytime check, E2 (KITTI), E4 (re-run with E2) and E7 (Dark Zurich) on 2026-12-03/04 (code `7246cff`, D59, D62). Results unpacked into `results/`, `report-assets` rebuilt on the laptop, README results section filled.
- **Headline results** (all from `results/report_assets/RESULTS.md`): on real night images most methods change mIoU by less than half a point; HE hurts (SegFormer-B0 -3.2, B2 -2.0 points, significant); gamma + CLAHE gives +1.7 points on Mask2Former (significant). E2: darkness costs about 35 points (B0 65.2% -> 30.4% at L4); gentle methods win back 1-2 points at most; the noise test shows noise costs about 16 points at L3 and, without noise, adaptive gamma gains +3.9 (B0). E7 (Dark Zurich): no significant change. Day vs night: the same models score 42-47 points lower at night. E6: the selector does not beat the best fixed method; the oracle shows +1.2 points of room.
- **Study guide:** `docs/PROJECT_GUIDE.md`. **Web app:** multi-page (D61), live at https://lowlight-image-enhancement.streamlit.app (D63); every result is shown on the site (D65, D66).
- **Next:** push, deploy on Streamlit Community Cloud (D63), test it with real phone photos; then write the workflow guide and the knowledge book.
- Trial-run folders (`results/*_dev/`) are kept locally but ignored by Git.

## Done
### M0 (2026-11-19)
- Repo at `C:\Projects\lowlight-seg`, Git initialised (branch `main`).
- Python 3.12.10 installed (winget), `.venv` created.
- `.gitignore`, this file, `docs/PID.md` (copy of PID v1.1), `docs/DATA.md`, `docs/EXPERIMENTS.md` (stub).
- `pyproject.toml` (package + ruff + pytest config), `requirements.txt` (pinned).
- `configs/default.yaml`, `configs/darkness_levels.yaml` (starting values, not yet calibrated).
- `src/lowlight/config.py` (load, merge, validate YAML), `src/lowlight/labels.py` (classes, palette, labelId→trainId LUT, VOC mapping, id2label check).
- Tests: `tests/test_config.py`, `tests/test_labels.py`.
- Explanations: `docs/explanations/setup.md`, `config.md`, `labels.md`.
- `results/ENVIRONMENT.md`.
- Checks: 25 tests pass, `ruff check` and `ruff format --check` clean, `pip install --dry-run -r requirements.txt` resolves all pins together, and a fresh clone + new venv + README steps passed all tests.

### M1 (2026-11-19, code part)
- `src/lowlight/datasets.py`: RGB/BGR-safe image and label reading (also non-English paths), finders for ACDC night / Cityscapes val / Dark Zurich val / plain folders, `select_subset` (seeded dev subsets), `build_dataset`, `check_datasets` + report.
- `src/lowlight/data_prep.py`: extract only needed files from official zips, make/unpack Drive zips, Cityscapes download with our own login (Colab).
- `src/lowlight/cli.py` with `check-data`; `scripts/check_data.py`; `scripts/pack_code.ps1` (git archive -> zip for Colab).
- `notebooks/colab_data_setup.ipynb`: rehearsed locally end to end with a fake `google.colab`, fake Drive and a fake ACDC zip with real counts (400/106 kept; fog, test and colour previews dropped; check-data OK for ACDC). The real Cityscapes download could not be rehearsed (needs an approved account).
- Tests: 54 pass (`test_datasets.py`, `test_data_prep.py`, `test_cli.py`, shared fake data in `conftest.py`).
- Explanations: `datasets.md`, `data_prep.md`, `cli.md`.

### M2 (2026-11-19, code part)
- `src/lowlight/enhance.py`: registry + none, gamma, he, clahe, gamma_clahe, adaptive_gamma (L channel of LAB for HE/CLAHE; LUT for gamma; flat-image guard).
- `src/lowlight/darken.py`: Poisson-Gaussian darkening L0-L4, CRC32 per-image seed (D2), noise-free ablation.
- `src/lowlight/features.py`: 9 selector features (L on 0-1 scale, D3), Immerkær noise estimate (D31).
- `src/lowlight/calibrate.py` + `scripts/calibrate_darkness.py`: bisection fit of L3/L4 alpha so they bracket real night mean lightness; YAML rewrite; histogram figure.
- Tests: `test_enhance.py`, `test_darken.py`, `test_features.py`, `test_calibrate.py`. Explanations: `enhance.md`, `darken.md`, `features.md`.

### M3 (2026-11-19, code part)
- `metrics.py` (bincount confusion matrix, IoU/Dice/PA/class acc, NaN rule D5, save/load .npz), `stats.py` (paired bootstrap CI with weighted resampling, Wilcoxon, `Comparison.significant`).
- `models.py` (SegFormer/Mask2Former wrappers, short-side resize, model mean/std, id2label remap, Mask2Former padding + manual post-processing D36, cached loading), `evaluate.py` (darken -> enhance -> predict -> score loop).
- `viz.py` (colorize, overlay, error map, comparison grid, legend, histogram chart, colour-blind method colours), CLI `enhance` and `segment`.
- `scripts/model_check.py` (scores + sanity rule + example grids), `scripts/build_notebooks.py` (source of both Colab notebooks), `notebooks/colab_model_check.ipynb`.
- Tests: `test_metrics.py` (hand-made 4x4 example), `test_stats.py` (CI contains the true difference), `test_viz.py`, `test_models.py` (slow real-model tests for Colab), `test_evaluate.py`, `test_model_check_script.py`. Explanations: `metrics.md`, `stats.md`, `models.md`.

### M4 (2026-11-29, code part)
- `runner.py`: conditions from YAML (methods / fixed params / grids / `from_best`), per-model image limits, darkness levels + noise ablation, resumable per-condition saving (`cm/*.npz`, `conditions/*.csv|json`), aggregation into `summary.csv` (mIoU with bootstrap CI, change vs none with paired CI + Wilcoxon), `per_image.csv`, `per_class.csv`, `meta.json`, `run.log`, sample comparison grids, `best_params.json` (E3), protocol guard, speed experiment (E5).
- `timing.py` (warm-up + median timing, GPU sync). `analysis.py` (charts for E1/E2/E3/E5/E6 from saved files; E4 class-wise deltas + ranking + heatmaps). New charts in `viz.py`.
- Configs `configs/experiments/e1`-`e7`. CLI `run`, `analyse`, `report-assets`. `notebooks/colab_run.ipynb`.
- New methods `adaptive_gamma_clahe` (for the rule) and `agcwd` (stretch). Test model `dummy` (`BrightnessSegmenter`).
- Tests: `test_runner.py` (smoke, resume = no work + identical CSVs, levels/ablation, sweep + params_from, protocol guard, speed), `test_timing.py`, `test_analysis.py`, `test_notebooks.py`.
- Explanations: `runner.md`, `timing.md`, `analysis.md`, `viz.md`; `docs/EXPERIMENTS.md` complete.

### M5 (2026-11-29, code part)
- `selector.py`: oracle labels with the 0.5-point "prefer none" margin, rule-based selector with thresholds searched on train, decision tree (depth 3) + random forest with 5-fold CV, E6 comparison (none / best fixed chosen on train / rule / tree / forest / oracle) with bootstrap CIs, `weights/selector.joblib`, decision-tree figure, plain-English explanation of each choice.
- Tests: `test_selector.py` (rule choices, learned selector on a tiny table, full E6 run). Explanation: `selector.md`.

### M6 (2026-11-29, code part)
- `app/streamlit_app.py` (upload or sample, model choice, methods + sliders, darken toggle, auto-select with reasons, GT scores, histograms, timing, ZIP download) and `src/lowlight/demo.py` (input checks, run, tables, ZIP).
- `scripts/copy_samples.py`, `notebooks/colab_demo.ipynb` (real models + free public link).
- Tests: `test_demo.py` (input handling, tables, ZIP, and the page itself with Streamlit AppTest). Explanation: `demo.md`.

### M7 (2026-11-29, code part)
- `report.py` + `scripts/make_report_assets.py`: every table as CSV + Markdown, every figure as PNG + PDF, `RESULTS.md`, README results section generated between markers ("not yet run" until results exist).

### Audit (2026-11-29)
- `pytest`: 229 passed (3 slow model tests run on Colab). `ruff check` and `ruff format --check` clean.
- Full pipeline run through the CLI on a synthetic dataset in the real ACDC / Cityscapes / Dark Zurich layouts with the test model: check-data, E3 -> E1 -> E2 -> E4 -> E5 -> E6 -> E7, `analyse`, `report-assets`; every chart, table and sample grid opened and checked by eye.
- Resume checked (second run: 0 conditions run, all skipped); protocol guard checked (refuses a different inference size); `enhance`, `segment`, `copy_samples.py`, `make_report_assets.py` checked by hand.
- Streamlit app started as a real server (health check OK, page served) and tested with AppTest (sample + ground truth, auto-select, darkening).
- The code zip (`git archive`, as `pack_code.ps1` makes it) unpacked into a fresh folder: all tests pass there.
- Found and fixed: Windows path-length error for long condition names (D53), tracebacks for simple user mistakes in the CLI (D54), missing end time in E4/E6 metadata, chart labels overlapping error bars.

## Open problems / waiting
- Dataset access: ACDC and Cityscapes registration (personal email, D20). Blocks the M1 checkpoint.
- Confirm which Google account holds the project Drive and runs Colab (D27).
- First real run of `colab_data_setup.ipynb` (ACDC + Cityscapes downloads are untested against the real servers).
- Group member names and supervisor name: added at the END of the project (D17).
- First Colab session: check Colab's Python version and that the pinned requirements install there.

## Decision log
| Date | ID | Decision | Why |
|---|---|---|---|
| 2026-11-19 | D1 | Repo lives at `C:\Projects\lowlight-seg`, not inside OneDrive. | OneDrive would sync `.venv`, ~25 GB of data and `.git` (risk of corruption); path had spaces. |
| 2026-11-19 | D2 | Per-image random seed = `seed + zlib.crc32(image_id)` instead of `seed + hash(image_id)`. | Python's `hash()` of strings changes every run (hash randomisation), so results would not be reproducible. |
| 2026-11-19 | D3 | L channel is always scaled to 0-1 in features, selector and `adaptive_gamma`. | OpenCV 8-bit LAB gives L in 0-255; the PID thresholds (e.g. mean L ≥ 0.40) assume 0-1. |
| 2026-11-19 | D4 | `adaptive_gamma` clamps mean L to at least 1/255 before `log`. | All-black image would give `log(0) = -inf`. |
| 2026-11-19 | D5 | mIoU stored as 0-1. Selector "within 0.5 mIoU points of none" = difference < 0.005. A class is NaN only if it has no GT and no predicted pixels; a class predicted but absent in GT gets IoU 0 (standard Cityscapes). Classes averaged are recorded per experiment. | PID wording was ambiguous. |
| 2026-11-19 | D6 | Add `adaptive_gamma` `target_mean ∈ {0.35, 0.45, 0.55}` to the E3 sweep. | E1 uses "best params from E3" for adaptive_gamma, but E3 did not sweep it. |
| 2026-11-19 | D7 | Laptop has an NVIDIA RTX 3060 Laptop GPU (6 GB) and 7.4 GB RAM. Full runs may be done locally with a CUDA PyTorch build instead of (or as well as) Colab. To be confirmed at M3. | Hardware check in M0. |
| 2026-11-19 | D8 | PyTorch/torchvision are **not** in `requirements.txt`; they are installed first from pytorch.org (CPU or CUDA build), as PID 6 step 3 says. Their tested versions will be recorded in `results/ENVIRONMENT.md` at M3. | The right wheel depends on CPU vs CUDA. |
| 2026-11-19 | D9 | `requirements.txt` pins the latest versions on PyPI today. Only numpy, pyyaml, pytest and ruff are installed and tested in M0; the rest are installed and verified when first needed (M2/M3/M6) and re-pinned if anything clashes. | Keep the laptop install light in M0. |
| 2026-11-19 | D10 | `.gitignore` also ignores `results/**/cm/`, `*.npz`, `*.npy`, `run.log`, `*.zip`. | E2 alone produces ~18,000 confusion-matrix files; CSV + `meta.json` are enough in Git, and matrices can be regenerated. |
| 2026-11-19 | D11 | If SegFormer-B0 scores below 65% mIoU on Cityscapes val at short side 512, also test at 1024 before declaring a bug. | The `-1024-1024` checkpoint may lose more at 512 with whole-image inference than the paper's protocol. |
| 2026-11-19 | D12 | Package is installed in editable mode (`pip install -e . --no-deps`) and pytest also has `pythonpath = ["src"]`. | So `python -m lowlight.cli` works from anywhere and tests work even before installing. |
| 2026-11-19 | D13 | Windows long-path support is OFF on this laptop. Keep the repo at a short path; README warns about it. | A fresh-venv test in a long temp folder failed installing NumPy (path > 260 characters). |
| 2026-11-19 | D14 | `ruff format` excludes `docs/` (Markdown code blocks). | PID.md must stay word for word; explanation snippets are hand-aligned for teaching. |
| 2026-11-19 | D15 | **Cloud-only workflow.** Datasets, model weights and all model runs (dev and full) live on Google Colab + our private Google Drive. The laptop only holds the code and a light venv (no PyTorch, no datasets). Replaces D7; D8 now means PyTorch is only installed on Colab. | Keep data and heavy runs off the laptop. |
| 2026-11-19 | D16 | **No GitHub at first** (no repo, no push). Code reaches Colab another way (zip on Drive). Replaced by D41. | Keep the code private while it was being set up. |
| 2026-11-19 | D17 | README: no member/supervisor names until the end; other details filled in now. | Names are confirmed at the end. |
| 2026-11-19 | D18 | **Zero cost.** Only free tiers: Colab free (T4 GPU), Google Drive free 15 GB, Kaggle Notebooks as backup GPU, Hugging Face (no token needed). Supabase is not used: its free storage (about 1 GB, 50 MB per file, project pauses when idle) is far too small for the datasets and adds nothing Drive does not already do. No API keys are needed so far; if one ever is, it goes in Colab Secrets, never in code or Git. | Everything must be free and reliable. |
| 2026-11-19 | D19 | Cityscapes is downloaded **directly inside Colab** with the official `cityscapesScripts` downloader (`csDownload`, login via Colab Secrets); only the val split is kept and saved to Drive. ACDC: direct download in Colab if the site allows it, otherwise browser download then upload to Drive. | Keeps the 11 GB zip off the laptop and off Drive. |
| 2026-11-19 | D20 | Dataset accounts use a **personal** email (affiliation "GLA University"); GLA email only as a fallback if Cityscapes refuses. | University mail closes after graduation; data lives in personal Drive anyway. |
| 2026-11-19 | D21 | Code reaches Colab as `lowlight-code.zip` made by `scripts/pack_code.ps1` (`git archive`, commit id stored in the zip comment) and uploaded to Drive by hand. A private GitHub repo would be easier; switch later if needed. | GitHub not used yet (see D41). |
| 2026-11-19 | D22 | The check-data logic lives in `lowlight.datasets.check_datasets`; `scripts/check_data.py` and the CLI are thin wrappers (PID had the logic in the script). | One implementation, importable and unit-tested. |
| 2026-11-19 | D23 | Added `src/lowlight/data_prep.py` (not in the PID layout) for the cloud data workflow. | Needed for the cloud-only decision D15; keeps notebook cells short and the logic testable. |
| 2026-11-19 | D24 | Images are read with `np.fromfile` + `cv2.imdecode(IMREAD_UNCHANGED)`, then converted to RGB (gray -> RGB, BGRA -> RGB drop alpha, 16-bit -> top 8 bits). | `cv2.imread` fails on non-English Windows paths; one function handles every input type. |
| 2026-11-19 | D25 | opencv-python-headless 5.1.0.95 installed on the laptop. OpenCV 5 API checked: all functions used so far behave as in 4.x. | Needed for image tests (M1) and enhancement tests (M2). |
| 2026-11-19 | D26 | ACDC is downloaded automatically in Colab through the ACDC website's own JSON API (`https://acdc.vision.ee.ethz.ch/api`: login -> packages -> getPackageUri -> downloadPackage), with our own account from Colab Secrets. The code never accepts the licence automatically; it stops with a message if the licence is not yet accepted. Browser download + Drive upload stays as a fallback. Tested with a fake server and rehearsed; not yet tried against the real server (needs our account). | Less manual work. |
| 2026-11-19 | D27 | Only one Google account is used for the project Drive and Colab; which one is confirmed before the first real run. | Avoid putting project files in the wrong Drive. |
| 2026-11-19 | D28 | **NightCity added as a no-account real-night dataset** (Tan et al., IEEE TIP 2021; 4,297 night street images, public Google Drive links, non-commercial research terms), using the corrected **NightCity-fine** labels (Wei et al., ICCV 2023, DTP repo). Same rule as ACDC: tune on NightCity train, report on NightCity val. ACDC stays in the code; if we register later, results are reported on both (more evidence, not less). Folder layout and label format are not documented, so a flexible finder (`find_paired_tree`) detects them and the notebook saves `results/nightcity_layout.txt`; expected counts 2998/1299 from the paper, to be confirmed on the first run. | ACDC needs registration, which may take time. |
| 2026-11-19 | D29 | Cityscapes (controlled darkening, E2) has no equivalent no-account dataset with the same 19 classes. It stays planned; E2 waits until we register. Unofficial mirrors (e.g. on Hugging Face) are not used: the licences forbid redistribution. | Honest limit; does not block M2-M3. |
| 2026-11-19 | D30 | M2 started before the M1 checkpoint, (approved by the group). M1 is closed (tag `m1-done`) after the first real data check. | Data access is waiting on outside approval. |
| 2026-11-19 | D31 | Noise is estimated with Immerkær's method (numpy + OpenCV) instead of `skimage.restoration.estimate_sigma`. | No extra package on the laptop, fast enough for every image; tested to within 15% of the true sigma. |
| 2026-11-19 | D32 | Calibration compares night TRAIN brightness with Cityscapes val brightness (images only, no labels, no models). | Cityscapes val is the only daytime set we have; brightness statistics cannot leak accuracy into tuning. |
| 2026-11-19 | D33 | The per-method "L histogram before/after" plot is made in `viz.py` (M3); M2 provides the data (`features.l_histogram`) and the calibration histogram figure. | matplotlib is not installed on the laptop; plotting belongs with the other charts. |
| 2026-11-19 | D34 | `calibrate_darkness.py` defaults to `--night nightcity` (no account needed); `--night acdc_night` uses ACDC train as in the PID. | D28. |
| 2026-11-19 | D35 | `sliding_window=True` is not implemented yet (PID marks it optional); whole-image inference with short-side resize is used everywhere and recorded in metadata. | Keep one protocol; add only if the sanity check needs it. |
| 2026-11-19 | D36 | Mask2Former post-processing is done in our code (same formula as `post_process_semantic_segmentation`), with padding to a multiple of 32 and cropping the padding before upsampling. A slow test checks >98% agreement with the official function. | The official function would misalign non-padded/padded sizes; one consistent resize protocol for all models. |
| 2026-11-19 | D37 | Added `src/lowlight/evaluate.py` and `scripts/model_check.py` (not in the PID layout). Notebooks are generated from `scripts/build_notebooks.py`. | Shared inner loop for M3 checks and the M4 runner; notebooks reviewable as Python. |
| 2026-11-19 | D38 | On Colab only `transformers==5.23.0` is installed on top of Colab's preinstalled torch/numpy/OpenCV; the exact versions are printed and saved with results. The full pinned `requirements.txt` install is decided in M4. | Reinstalling numpy/OpenCV pins over Colab's packages risks breaking its torch build. |
| 2026-11-19 | D39 | Comparison grids and legends are drawn with OpenCV (no matplotlib); only charts use matplotlib (imported lazily). | Pictures can be made and tested on the laptop. |
| 2026-11-19 | D40 | GitHub repo `https://github.com/abhaykumardwivedi/Low-light-image-enhancement` added as remote `origin`. Datasets, weights and result images are never in Git (.gitignore), so a push contains only code, docs and small CSV/JSON. | Backup and easier Colab setup. |
| 2026-11-19 | D41 | The GitHub repo is **public** (replaces D16/D21). Colab can get the code with `git clone` instead of a zip. Git history was restarted from one clean commit. | Public repo is fine for the group; no token needed in Colab. |
| 2026-11-29 | D42 | All remaining milestones (M4-M7) were built in one go without stopping at each checkpoint. Each milestone is tagged `mN-done` only after its real run on Colab. | Group decision to finish all code first; the data runs follow. |
| 2026-11-29 | D43 | Light analysis packages (scipy, scikit-learn, joblib, matplotlib, tqdm, Pillow, streamlit) installed on the laptop at the pinned versions; still no PyTorch on the laptop. | Needed to test the selector, charts, report assets and demo locally. |
| 2026-11-29 | D44 | Per-condition results are stored as one compressed `.npz` per condition (image ids + all per-image confusion matrices) instead of one file per image. | Same information, far fewer files on Drive (E2 alone would be about 18,000 files). |
| 2026-11-29 | D45 | Built-in test model `dummy` (labels pixels by brightness). Used by tests and for laptop trials of the whole pipeline; never used for real results (separate `results_test/` folder, ignored by Git). | Lets every step run without PyTorch or downloads. |
| 2026-11-29 | D46 | New method `adaptive_gamma_clahe` added: the rule-based selector's "gamma + CLAHE with the adaptive gamma" (PID 9.8) needs it as a real method. `agcwd` (stretch goal) implemented and included in E1, E3 and E5. | PID 9.8 and Section 3 stretch goals. |
| 2026-11-29 | D47 | The runner refuses to resume a results folder made with a different inference size, seed or image limit. | PID 9.4: one protocol per comparison. |
| 2026-11-29 | D48 | E4 uses E1 (real night) and E2 at L2, L3 and L4 as sources. | The classes most affected by darkness show up at the darker levels. |
| 2026-11-29 | D49 | E6 runs every candidate on train and val inside `results/e6_selector/{train,eval}`; the "best fixed" method is chosen on train. Candidates: none, gamma, clahe, gamma_clahe, adaptive_gamma, adaptive_gamma_clahe. The saved selector is the tree unless the forest's CV accuracy is more than 5 points higher. | Keeps the evaluation split untouched until the final comparison; the tree can be explained in the viva. |
| 2026-11-29 | D50 | Demo with real models runs on Colab through a free Cloudflare quick tunnel (`colab_demo.ipynb`); the laptop can run the app with the test model. | Cloud-only rule (D15) and zero cost (D18). |
| 2026-11-29 | D51 | Code still reaches Colab as the zip from `scripts/pack_code.ps1` (no push to GitHub until the group decides). | Group decision: keep everything local for now. |
| 2026-11-29 | D52 | DeepLabV3 (mapped classes) and Zero-DCE++ stretch goals not implemented. | Optional in the PID; time is better spent on the real runs. |
| 2026-11-29 | D53 | Condition names use short parameter names (`clip2_tile8`, `g0.5`, `target0.45`); a parameter part longer than 32 characters is cut and given an 8-character checksum. Sample pictures are stored in short checksum folders. The full parameters stay in the `params` column. | Windows refuses paths longer than 260 characters; found in the audit. |
| 2026-11-29 | D54 | The CLI prints one clear "Error: ..." line (exit code 2) for wrong settings, unknown methods or missing files; `-v` shows the full traceback. | Easier to use and to demonstrate. |
| 2026-11-29 | D55 | Everything heavy stays online (reconfirmed): datasets, model downloads, every model run and all result storage are on Google Colab + Google Drive. The laptop only holds the code. | Group decision; the project must not depend on one laptop. |
| 2026-12-03 | D56 | Team branches on GitHub (configs, tests, sample copier, report script, src copies) merged into `main` keeping the tested local version of every file. Dropped from their versions: `configs/test.txt`, `src/lowlight/test.txt`, the misnamed `scripts/make report assests.py`, and older partial copies of `runner.py`, `selector.py`, `analysis.py`, `demo.py`, `report.py`, `timing.py` and their tests. The commit history of the team branches was tidied and force-pushed once; team members should re-clone or run `git fetch origin` then `git reset --hard origin/<branch>`. | One source of truth; the local version passes all 230 tests and ruff. |
| 2026-12-03 | D57 | Notebook settings now have `TRIAL` (20-image test, `*_dev` folders, ignored by the report) and `LIMIT` (real results on a fixed seeded subset; the image count is saved in `meta.json` and shown in every report table). If ACDC is not available, NightCity train/val is the night dataset (tuning still only on train, reporting only on val); E2 waits for Cityscapes. | Presentation deadline: ACDC and Cityscapes account approval can take days, NightCity needs no account. |
| 2026-12-03 | D58 | Final results come from a 300-image subset of NightCity-fine train/val (not ACDC night val as in the PID); M1/M2/M3 tags wait for ACDC/Cityscapes, so no `mN-done` tags yet. | Presentation deadline; the subset size is shown in every table. |
| 2026-12-03 | D59 | No-account datasets added: KITTI semantics (200 labelled daytime images, Cityscapes labelIds) stands in for Cityscapes val in the darkness calibration, E2 and a daytime reference score; Dark Zurich val (50 night images) is downloaded automatically for E7. Both come from free direct links (`data_prep.KITTI_SEMANTICS_URL`, `DARKZURICH_VAL_URL`). New `notebooks/colab_finish.ipynb` runs only these parts plus E4 and the report. Cityscapes is still used automatically when its account works. | Cityscapes approval can take days; the presentation is on 2026-12-04. Same class set and labelId format, so no model or metric changes are needed. |
| 2026-12-04 | D60 | Public demo website: `deploy/huggingface/` (Dockerfile + Space card) builds the Streamlit app from the public GitHub repo on a free Hugging Face Space (CPU basic, Docker SDK). CPU PyTorch; SegFormer-B0 is downloaded at build time. Without a trained selector file the app uses the rule-based selector. Steps in README "Demo". | Anyone can try the method in a browser without Colab or GitHub; free tier only. |
| 2026-12-04 | D61 | Web app rebuilt as a multi-page product-style app (`app/views/`: Home, Analyse, Batch, Research results, About; shared `app/ui.py`; theme in `.streamlit/config.toml`). New `lowlight.product` (scene breakdown, batch rows, findings read from `results/` CSVs at run time). Analyse defaults to automatic mode with the E3-tuned parameters. | Usable by people outside the project; no hard-coded numbers (rule 2). Model weights and datasets stay non-commercial, stated on the About page. |
| 2026-12-04 | D62 | Finish run results added: calibration (KITTI day vs NightCity night, L3/L4 bracket the night mean lightness 0.204; `configs/darkness_levels.yaml` updated to the calibrated values that E2 used), KITTI daytime reference, E2 on KITTI (B0 200 images, B2 100), E4 re-run with E2, E7 on Dark Zurich. The first 16 of 72 E2 conditions ran on a CPU (Colab gave no GPU at first; the notebook only warns), the other 56 on the T4 GPU after a restart; the runner resumed, same code, settings, seed and images. E4 now averages 48 comparisons (E1 + E2), so its class ranking replaced the E1-only ranking. Web app Research page also shows E2. | Complete set of experiments for the presentation. CPU/GPU float differences are negligible for mIoU. |
| 2026-12-04 | D63 | Public website moved to **Streamlit Community Cloud** (free): Hugging Face now needs a paid plan for Docker and Gradio Spaces (only static Spaces stay free). `app/requirements.txt` (read by Community Cloud next to the entry file) pins CPU PyTorch 2.14.1 and torchvision 0.29.1 wheels for Python 3.12 plus the project pins. With the secret `LOWLIGHT_HOSTED=1` the test model is hidden; all three real models are offered, and the app keeps only one model in memory at a time (`st.cache_resource(max_entries=1)` plus clearing `load_segmenter`'s cache), because the free app has about 1-2.7 GB of memory. A shared lock (`OnePhotoAtATime` in `app/ui.py`) lets only one photo be segmented at a time across all visitors, and Mask2Former batches are capped at 10 photos (about 10-20 s per photo on the free CPU). The Hugging Face Dockerfile stays for paid or other Docker hosts. | Zero-cost rule; deploys straight from the public GitHub repo. |
| 2026-12-04 | D64 | GitHub repository renamed to `abhaykumardwivedi/Lowlight-image-enhancement`. Remote, README, notebooks (`REPO_URL`) and deployment files updated; GitHub redirects the old name. | Matches the project and website name. |
| 2026-12-04 | D65 | Website shows every result on the page: the Research results page draws all experiments (E1-E7, calibration, day vs night) as charts and tables; the Batch page shows each photo (original, enhanced, labels), summary charts and the table, and keeps them after reruns. Downloads (CSV/ZIP) stay optional and no longer rerun the page. Batch ZIP stores enhanced/overlay as JPG (masks stay PNG). | Users should see results without downloading files; JPG keeps a 50-photo batch small in memory. |
| 2026-12-04 | D66 | Analyse page gets an "Our experiments" tab (both modes): how the method used on the photo did in E1 with the same model, then every experiment in sub-tabs. The charts live in one module (`app/research.py`) shared with the Research results page. Repository cleaned: `deploy/huggingface/` (Docker files from D60) removed, since free Hugging Face Spaces no longer run Docker and the site runs on Streamlit Community Cloud. Notebooks and scripts stay: they are how every result was produced. | Users see the research next to their own photo; no unused deployment files in the public repo. |
