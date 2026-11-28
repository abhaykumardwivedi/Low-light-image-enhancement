# `runner.py` and `evaluate.py`: running an experiment

## What it does
An experiment file (for example `configs/experiments/e1_real_night.yaml`) lists the dataset, the
models, the darkness levels and the enhancement methods. The runner turns this into a list of
**conditions** (one model + one level + one method with its parameters), runs each condition on every
image, and saves the results. `evaluate.py` is the inner loop for one condition:
**darken (optional) -> enhance -> segment -> compare with the ground truth**.

## Key idea and analogy
Think of a school exam with many classes and many subjects. Each condition is "one class sits one
subject". The runner is the exam office: it works through the timetable, files each finished paper
straight away, and if the power goes off it only re-does the papers that were not filed yet.
That is what **resumable** means, and it matters because free Colab sessions can disconnect.

## Walkthrough of the important lines

```python
cond = make_condition(model, method, params, level, noise, limit)
if is_done(exp_dir, cond):
    continue
```
Every condition gets a short, stable file name such as `segformer_b0__L3__gamma__g0.5`
(model, level, method, parameters with short names; the full parameters are in the `params`
column). If `conditions/<name>.json` exists, the condition is finished and skipped.

```python
np.savez_compressed(cm_path, ids=np.array(ids), cms=cms)
write_csv(... f"{cond.key}.csv", rows)
(... f"{cond.key}.json").write_text(...)   # written LAST
```
The per-image confusion matrices are saved first, then the per-image rows, and the summary `.json`
last. So a condition only counts as "done" when all its files exist.

```python
check_same_protocol(exp_dir, cfg)
```
If a results folder was made with another inference size, seed or image limit, the runner refuses
to continue in it. Otherwise numbers measured in different ways could end up in one table.

```python
{method: gamma_clahe, from_best: {gamma: 3, clahe: 3}}
```
In E3 this line means: "after the gamma and CLAHE rows are finished, try every combination of the
3 best gamma values and the 3 best CLAHE settings". `write_best_params` then saves the winners to
`best_params.json`, and E1, E2, E5 and E6 read them with `params_from: e3_param_sweep`.

At the end, `aggregate()` rebuilds `summary.csv` (with 95% bootstrap confidence intervals against
`none`, from `stats.py`), `per_image.csv` and `per_class.csv` from all finished conditions, and
`meta.json` records the config, code version (Git commit), library versions, device and times.

## Experiment types
| `type:` | Experiments | What runs |
|---|---|---|
| `conditions` | E1, E2, E3, E7 | models on images (this file) |
| `speed` | E5 | `run_speed`: timing only (see `timing.md`) |
| `classwise` | E4 | `analysis.run_classwise`: no model, re-uses E1/E2 files |
| `selector` | E6 | `selector.run_selector_experiment` |

## Viva questions
1. **What happens if Colab disconnects in the middle of E2?**
   Run the same command again. Every finished condition has its `.json` file and is skipped, so only
   the unfinished condition is repeated.
2. **Why are parameters tuned on ACDC train and not on val?**
   If we picked the best gamma by looking at the evaluation images, the reported score would be
   too optimistic (we would be "studying the exam paper"). Tuning on train keeps val honest.
3. **Why save per-image confusion matrices?**
   Every metric (IoU, Dice, accuracy) and every bootstrap interval can be recomputed from them later
   without running the models again.
4. **What is a "condition"?**
   One combination of model, darkness level (or real night), noise on/off and enhancement method with
   its parameters. Each one gives one row in `summary.csv`.
