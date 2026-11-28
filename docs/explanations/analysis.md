# `analysis.py` and `report.py`: charts, tables and the report assets

## What it does
`analysis.py` makes every chart **only from saved result files** (`summary.csv`, `per_class.csv`,
`speed.csv` ...). No model is run. It also contains experiment E4, the class-wise analysis.
`report.py` collects everything for the written report: each table as CSV and as a Markdown table
(easy to paste into Word), every chart as PNG and PDF, and a `RESULTS.md` overview in
`results/report_assets/`. It also refreshes the "Results" section of `README.md`.

## Key idea and analogy
The experiments are the cooking; analysis is plating the food. Because the plating only uses what is
already cooked (saved files), we can re-plate as often as we like without cooking again. And because
no number is typed by hand, every number in the report can be traced back to a file.

## The charts
| Experiment | Chart | Question it answers |
|---|---|---|
| E1 | bar chart of mIoU per method with 95% CI, and of the change vs `none` | RQ1: does enhancement help on real night images? |
| E2 | line chart: mIoU vs darkness level L0-L4, one line per method; noise ablation bars | RQ2: how much is lost, how much is recovered? |
| E3 | gamma line, adaptive-target line, CLAHE clip x tile heatmap | RQ3: which settings work best? |
| E4 | heatmap: change in IoU per class (blue = better, red = worse) | RQ4: which classes benefit? |
| E5 | scatter: total time per image vs mIoU | RQ5: is it fast enough? |
| E6 | bar chart of none / best fixed / rule / learned / oracle; decision-tree picture | RQ6: does the selector help? |

Every method has the same colour in every chart (the colour-blind-friendly Okabe-Ito palette).

## Walkthrough of the important lines

```python
deltas = {c: num(r[c]) - num(b[c]) for c in CLASSES}
```
E4: for each class, the IoU with the method minus the IoU without enhancement (`none`), for the same
model and the same images.

```python
has_results = any((exp_dir / f).is_file() for f in ("summary.csv", "speed.csv", "delta_iou.csv"))
if not has_results:
    status_rows.append({"Experiment": title, "Status": "not yet run"})
```
An experiment without result files is reported as "not yet run", never with made-up numbers.

## Viva questions
1. **Where does each number in your report come from?** From a CSV file in `results/`, written by the
   runner; `report-assets` only formats it.
2. **Why show confidence intervals as error bars?** A bar alone hides how uncertain the number is;
   the error bar shows the range the true value very likely lies in.
3. **What does a red cell in the E4 heatmap mean?** That class got a lower IoU with that method than
   with no enhancement.
4. **Can you rebuild the figures without a GPU?** Yes: `python -m lowlight.cli report-assets` only
   reads saved files.
