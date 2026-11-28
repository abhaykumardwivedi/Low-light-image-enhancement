# Experiments

What each experiment does and how to run it. The design is in [PID Section 9.7](PID.md); the
runner is explained in [explanations/runner.md](explanations/runner.md).

| ID | Name | Data | Config | Question |
|---|---|---|---|---|
| E3 | Parameter sweep | ACDC night **train** (400) | `e3_param_sweep.yaml` | RQ3: best gamma, CLAHE clip/tile, adaptive target |
| E1 | Real-night baseline | ACDC night **val** (106) | `e1_real_night.yaml` | RQ1: does enhancement help on real night images? |
| E2 | Controlled darkness | Cityscapes val (500), levels L0-L4 + noise ablation at L3 | `e2_controlled_darkness.yaml` | RQ2: how much is lost / recovered per level? |
| E4 | Class-wise analysis | re-uses E1 and E2 | `e4_classwise.yaml` | RQ4: which classes benefit? |
| E5 | Speed | 50 ACDC val images | `e5_speed.yaml` | RQ5: fast enough for real time? |
| E6 | Adaptive selector | train on ACDC train, test on ACDC val | `e6_selector.yaml` | RQ6: does a per-image selector beat the best fixed method? |
| E7 | Cross-dataset (stretch) | Dark Zurich val (50) | `e7_cross_dataset.yaml` | do the findings carry over? |

**Order:** E3 first (it writes `results/e3_param_sweep/best_params.json`, which E1, E2, E5 and E6
read), then E1, E2, E4, E5, E6, E7. Current status of each: see `results/report_assets/RESULTS.md`
(made by `report-assets`) or the Results section of the README.

## Rules that keep the results honest
- Parameters and the selector are tuned on the night **train** split only; headline numbers are on
  the **val** split (PID Section 8).
- The segmentation models are never trained or fine-tuned.
- Every comparison with `none` has a paired bootstrap 95% confidence interval (1,000 rounds) and a
  Wilcoxon test; a change is called significant only if the interval excludes zero.
- One inference protocol per results folder: the runner refuses to mix inference sizes, seeds or
  image limits in one folder.
- Every number in a table or chart comes from a file written by the runner.

## How to run

### Full runs: Google Colab (GPU)
Open `notebooks/colab_run.ipynb` in Colab, choose a T4 GPU runtime and press *Run all*. Results are
written straight to `My Drive/lowlight-seg/results/`; if Colab disconnects, press *Run all* again
and finished parts are skipped. At the end it builds the report assets and
`My Drive/lowlight-seg/results_for_laptop.zip`. Unzip that into the project's `results/` folder and
run `python -m lowlight.cli report-assets` on the laptop to refresh the README.

If ACDC is not available yet, the notebook uses NightCity as the real-night dataset (same rule:
tune on its train split, report on its val split). E2 runs only when Cityscapes is available.

### Single commands (Colab, or any machine with PyTorch)
```powershell
python -m lowlight.cli run --config configs/experiments/e3_param_sweep.yaml
python -m lowlight.cli run --config configs/experiments/e1_real_night.yaml --analyse
python -m lowlight.cli run --config configs/experiments/e2_controlled_darkness.yaml
python -m lowlight.cli run --config configs/experiments/e4_classwise.yaml
python -m lowlight.cli run --config configs/experiments/e5_speed.yaml
python -m lowlight.cli run --config configs/experiments/e6_selector.yaml
python -m lowlight.cli report-assets
```
Useful options: `--limit 20` (development run), `--dataset nightcity`, `--results-root <folder>`,
`--experiment <folder name>`, `--short-side 1024`.

### Trying the whole pipeline on a laptop without PyTorch
The built-in test model `dummy` (it labels pixels by brightness only) lets every step run on a
laptop. Its numbers mean nothing; it only shows that the pipeline works. Use a separate results
folder so real results are never mixed with test ones:
```powershell
python -m lowlight.cli run --config configs/experiments/e1_real_night.yaml --models dummy --results-root results_test --limit 20 --analyse
```

## Outputs of a `conditions` experiment (`results/<experiment>/`)
| File | Content | In Git? |
|---|---|---|
| `summary.csv` | one row per condition: mIoU with 95% CI, Dice, pixel accuracy, change vs none with CI, Wilcoxon p, median times | yes |
| `per_image.csv` | one row per image and condition | yes |
| `per_class.csv` | IoU of each of the 19 classes per condition | yes |
| `meta.json` | config, Git commit, library versions, device, inference size, start/end time, where the parameters came from | yes |
| `best_params.json` | (E3 only) chosen parameters | yes |
| `figures/*.png, *.pdf` | charts | no (rebuild with `analyse`) |
| `samples/*.png` | comparison grids for a few images | no |
| `cm/*.npz` | per-image confusion matrices | no (large; kept on Drive) |
| `conditions/` | per-condition working files used for resuming | no |
| `run.log` | log of the run | no |

E5 writes `speed.csv`; E4 writes `delta_iou.csv` and `class_ranking.csv`; E6 writes `summary.csv`
(one row per strategy), `choices_eval.csv`, `train_labels.csv`, `rule.json`, `rule_search.csv`,
`cv_accuracy.csv`, the decision-tree figure, and `weights/selector.joblib`.
