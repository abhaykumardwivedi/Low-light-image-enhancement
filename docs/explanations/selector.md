# `selector.py`: choosing the enhancement for each image (experiment E6)

## What it does
Instead of one method for every image, the selector looks at simple statistics of each **input**
image (brightness, noise, contrast ... from `features.py`) and chooses the method that suits it,
including **"none"** when enhancement would not help. Two versions:

- **Rule-based (v1):** bright enough -> none; dark and noisy -> adaptive gamma only (CLAHE would make
  the noise stronger); dark and clean -> adaptive gamma + CLAHE. The two thresholds are tried on a
  small grid and the best pair on the **training** images is kept.
- **Learned (v2):** a small **decision tree** (depth 3, so it can be drawn) and a **random forest**
  learn to predict each training image's best method from its features.

The segmentation model is never trained. Only this small classifier is.

## Key idea and analogy
A photographer does not apply the same filter to every photo: a bright photo is left alone, a dark
grainy one is brightened gently, a dark clean one gets more contrast. The selector writes these
habits down (rule) or learns them from examples (tree).

## Walkthrough of the important lines

```python
labels = oracle_labels(train_miou, methods)       # NONE_MARGIN = 0.005
```
For every training image we know the mIoU of every method (from the runner). Its "oracle label" is
the best method, but if that method beats `none` by less than 0.5 mIoU points, the label is `none`:
we prefer doing nothing when the gain is negligible.

```python
DecisionTreeClassifier(max_depth=3)
cross_val_score(model, X, y, cv=StratifiedKFold(5))
```
The tree is trained on the 9 features and the oracle labels. 5-fold cross-validation trains on 4/5 of
the training images and tests on the remaining 1/5, five times, to estimate accuracy without touching
the evaluation split.

```python
"oracle (upper bound)": oracle_labels(eval_miou, methods, margin=0.0)
```
The oracle uses the ground truth to pick the best method per image. That is impossible in practice;
it only shows the best any selector could ever do.

## The E6 table (on the evaluation split)
| Strategy | Meaning |
|---|---|
| none | no enhancement for any image |
| best fixed | the single method that was best on the **training** split |
| rule-based | v1 |
| learned: decision tree / random forest | v2 |
| oracle | upper bound |

The trained selector is saved to `weights/selector.joblib` and used by the demo's auto-select. If it
is missing, the demo uses the rule with default thresholds.

## Viva questions
1. **Why not train the segmentation model instead?** That needs many labelled night images and a lot of
   GPU time, and it changes the model. The selector is tiny, trains in seconds and works with any model.
2. **Why a depth-3 tree?** It can be drawn on one page and every decision explained in words, e.g.
   "mean lightness <= 0.21 and noise > 0.03 -> adaptive gamma".
3. **What is the oracle?** The best method per image chosen with the ground truth: an upper bound, not
   a usable method.
4. **How do you avoid cheating?** Thresholds, labels and the classifier use only the training split; the
   evaluation split is used once, for the final comparison. The "best fixed" method is also chosen on
   training data.
5. **Can the selector be worse than "none"?** Yes, if it picks a harmful method for some images. That is
   why it is compared against "none" with a 95% confidence interval.
