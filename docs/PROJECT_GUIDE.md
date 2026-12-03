# Project guide: Low-light image enhancement before semantic segmentation

GLA University final-year project. This guide explains the whole project in simple words, with the
real results, so every group member can present it and answer viva questions.

Every number in this guide comes from a file in `results/` that our code wrote. The full tables and
charts are in `results/report_assets/` (start with `RESULTS.md`).

---

## 1. The project in one paragraph

Self-driving cars and street cameras use **semantic segmentation**: the model gives every pixel a
class such as road, car, person or sky. These models are trained mostly on **daytime** pictures, so
they work badly at **night**. Retraining them needs big GPUs and many labelled night images. We asked
a cheaper question: **if we only brighten or clean up the night image with a simple classical method
(gamma, histogram equalization, CLAHE, ...) before giving it to an existing model, does the model
segment better?** We do not retrain any segmentation model. We measure the effect carefully, with
confidence intervals, on real night images, on three different models.

## 2. Research questions

| # | Question | Experiment | Status |
|---|---|---|---|
| RQ1 | Does classical enhancement improve a pretrained daytime model on real night images? | E1 | done |
| RQ2 | On images we darken ourselves, how much is lost and how much can each method recover? | E2 | not yet run (needs Cityscapes access) |
| RQ3 | Which parameter values work best (gamma value, CLAHE clip limit and tile size)? | E3 | done |
| RQ4 | Which object classes gain or lose the most? | E4 | done |
| RQ5 | Are the methods fast enough? | E5 | done |
| RQ6 | Can a small per-image "selector" choose the best method for each image? | E6 | done |

## 3. How the system works

```
night image ──> enhancement method ──> pretrained segmentation model ──> class map ──> compare with
 (NightCity)     (none, gamma, ...)     (SegFormer / Mask2Former)                      the true labels (mIoU)
```

1. **Load** a night image and its hand-made label map.
2. **Enhance** it with one method (or "none" for the baseline).
3. **Segment** it with a pretrained model (no training).
4. **Score**: compare the predicted classes with the true labels and compute mIoU.
5. **Repeat** for every image, method and model, then compare each method with "none" using
   statistics.

All heavy work (data, models, runs) happened on **Google Colab** with a free T4 GPU and Google Drive.
The laptop holds only the code.

## 4. Data

| Dataset | What it is | How we used it |
|---|---|---|
| **NightCity-fine** | Real night street pictures with corrected pixel labels (2,248 train, 1,299 val) | Tuning on **train**, final results on **val** |
| ACDC night | Real night pictures (planned main dataset) | Not used: account approval was still pending |
| Cityscapes val | Daytime pictures (for E2, our own darkening) | Not used yet: account approval pending |

- **Fixed subset.** Because of time, every experiment used a fixed, seeded subset of **300 images per
  split**. Seeded means the same 300 images are picked every time, so the run can be repeated
  exactly. The image count is printed in every result table.
- **Train / val separation.** All choices (best parameters, selector training) were made on
  **train** only. The final numbers are on **val** only. This avoids "tuning on the test set".
- **Labels** use the 19 standard Cityscapes classes; pixels with no label (value 255) are ignored.

## 5. The enhancement methods

All methods are classical image processing (OpenCV + NumPy). None of them learns anything.

| Method | Idea in one line | Parameters tuned in E3 |
|---|---|---|
| `none` | The original image (the baseline) | - |
| `gamma` | `out = 255 * (in/255)^gamma`; gamma below 1 lifts dark pixels more than bright ones | gamma 0.3 to 0.8 |
| `he` | Global histogram equalization of the lightness (L of LAB): spreads brightness over the full range | - |
| `clahe` | Histogram equalization in small tiles, with a "clip limit" so noise is not boosted too much | clip limit 1 to 4, tiles 4/8/16 |
| `gamma_clahe` | Gamma first, then CLAHE | best 3 gammas x best 3 CLAHE settings |
| `adaptive_gamma` | Picks a gamma per image so the mean lightness reaches a target | target 0.35 / 0.45 / 0.55 |
| `agcwd` | Adaptive gamma with weighting distribution (from the literature), on the V channel of HSV | alpha 0.25 / 0.5 / 0.75 |

Why LAB/HSV? Equalizing only the lightness channel keeps the colours natural. Equalizing R, G and B
separately would change the colours.

## 6. The segmentation models (used as they are, never retrained)

| Model | Size (parameters) | Trained on |
|---|---|---|
| SegFormer-B0 | 3.72 million | Cityscapes (daytime) |
| SegFormer-B2 | 27.36 million | Cityscapes (daytime) |
| Mask2Former (Swin-Tiny) | 47.41 million | Cityscapes (daytime) |

All three are public checkpoints from Hugging Face. The image is resized so its short side is 512
pixels, the model predicts, and the prediction is resized back to the label size.

## 7. How we measure

- **IoU** (Intersection over Union) for one class = overlap between predicted and true pixels
  divided by their union. **mIoU** = the average IoU over the classes. Higher is better.
- **Confusion matrix:** we count, over all images, how many pixels of true class A were predicted as
  class B. mIoU is computed from this total, which is the standard way.
- **95% confidence interval (bootstrap):** we resample the 300 images with replacement 1,000 times
  and recompute mIoU each time. The middle 95% of these values is the interval. It shows how sure we
  are.
- **Change vs none (paired):** the same images are used for both methods, so we resample image *pairs*
  and look at the difference. If the interval of the difference does **not** contain 0, the change is
  marked **significant**.
- **Wilcoxon signed-rank test:** a second test on the per-image differences. It answers a slightly
  different question (see the viva questions in section 11).

## 8. Results

### E3: best parameters (RQ3), SegFormer-B0 on NightCity **train** (300 images)

Baseline (none): **23.5%** mIoU.

| Method | Best setting | mIoU (%) |
|---|---|---|
| gamma | gamma = 0.8 | 23.6 |
| clahe | clip limit 1, tiles 4 | 23.1 |
| gamma_clahe | gamma 0.7, clip limit 1, tiles 4 | 23.3 |
| adaptive_gamma | target mean 0.35 | 23.4 |
| agcwd | alpha 0.25 | 22.7 |
| he | (no parameters) | 20.9 |

**The clear pattern: the gentler the change, the better.**
- Gamma: 0.3 gives 22.7%, then it rises steadily to 23.6% at 0.8 (the mildest value we tried).
- CLAHE: clip limit 1 is best for every tile size, and clip limit 4 with 16 tiles is worst (19.9%).
- Adaptive gamma and AGCWD: again the mildest setting wins.

Our starting guess (gamma around 0.5, clip limit around 2) was wrong. Strong brightening hurts.

### E1: real night images (RQ1), NightCity **val** (300 images)

mIoU in %, with the change vs none in points. "*" = significant (95% interval of the change does
not contain 0).

| Method | SegFormer-B0 | SegFormer-B2 | Mask2Former |
|---|---|---|---|
| none | 24.1 | 28.2 | 27.6 |
| gamma | 24.2 (+0.1) | 28.3 (+0.2) | 27.8 (+0.1) |
| he | 20.9 (**-3.2\***) | 26.1 (**-2.0\***) | 26.7 (-0.9) |
| clahe | 23.3 (**-0.8\***) | 28.1 (-0.0) | 27.9 (+0.3) |
| gamma_clahe | 23.9 (-0.3) | 28.8 (+0.6) | 29.4 (**+1.7\***) |
| adaptive_gamma | 24.2 (+0.1) | 28.6 (+0.4) | 28.2 (+0.5) |
| agcwd | 23.1 (**-1.0\***) | 27.9 (-0.2) | 27.6 (-0.1) |

What it means:
1. **Most methods change almost nothing** (within about half a point, not significant).
2. **Histogram equalization clearly hurts** (-3.2 and -2.0 points). It brightens everything
   strongly and also boosts noise and glare from street lights.
3. **Only one significant gain:** gamma + CLAHE on Mask2Former, **+1.7 points** (27.6% -> 29.4%,
   interval of the change [+0.1, +3.5]). The same method does not help SegFormer-B0.
4. **The model matters more than the enhancement.** Going from B0 to B2 adds about 4 points; the
   best enhancement adds at most 1.7.

**Answer to RQ1:** mostly **no**. Classical enhancement gives small or mixed effects on real night
images, strong methods hurt, and a mild combined method can help a strong model a little. This
agrees with earlier research (Sakaridis et al., 2020), which also found that test-time enhancement
does not fix the day-to-night gap: an enhanced night image still does not look like a daytime image
to the model (colours, glare, noise, light sources).

Sample pictures: `results/report_assets/figures/e1__sample__*.png` show the enhanced image, the
prediction, and an error map (green = correct, red = wrong) for each method.

### E4: which classes gain or lose (RQ4)

Average change in IoU over all 18 comparisons (3 models x 6 methods):

| Gains most | Change | Loses most | Change |
|---|---|---|---|
| train | +2.7 | motorcycle | -3.8 |
| sky | +2.2 | traffic sign | -2.9 |
| car | +1.8 | bicycle | -2.5 |
| bus | +1.8 | person | -1.7 |
| truck | +1.3 | terrain | -1.1 |

**Large objects** (sky, vehicles) gain a little, while **small and thin objects** (motorcycles,
bicycles, traffic signs, people) lose the most. A likely reason: enhancement also boosts noise and
blur, and small objects have few pixels, so noise changes their shape more. This matters for safety,
because people and bikes are the classes we care about most.

### E5: speed (RQ5)

Median time per image at full resolution (2048 x 1024). Methods on the CPU; models on the T4 GPU.

| Method (CPU) | ms | Model (GPU) | ms |
|---|---|---|---|
| gamma | 3.6 | SegFormer-B0 | 43.4 |
| agcwd | 15.4 | SegFormer-B2 | 119.1 |
| adaptive_gamma | 20.1 | Mask2Former | 187.9 |
| he | 40.9 | | |
| clahe | 51.8 | | |
| gamma_clahe | 59.7 | | |

Gamma is almost free (a lookup table). CLAHE-based methods cost 40 to 60 ms on the CPU at this large
size, which is about as long as SegFormer-B0 itself on a GPU. They could be made faster by running
them on smaller images or on the GPU. (Our first guess, "every method takes only a few
milliseconds", is true only for gamma.)

### E6: adaptive selector (RQ6), SegFormer-B0, NightCity val

The selector looks at 9 simple features of each image (mean brightness, contrast, noise estimate,
...) and picks a method. It was trained only on the train split.

| Strategy | mIoU (%) | Change vs none |
|---|---|---|
| none | 24.1 | - |
| best fixed method (gamma, chosen on train) | 24.2 | +0.1 |
| rule-based selector | 23.8 | -0.4 |
| decision tree | 24.1 | -0.0 |
| random forest | 24.2 | +0.1 |
| **oracle** (the best method per image, known only after seeing the answer) | **25.3** | **+1.2** (significant) |

- The **oracle** shows there *is* room: if we could always pick the right method per image, we would
  gain 1.2 points.
- Our learned selectors could not find that choice from simple image features. The 5-fold
  cross-validation accuracy was only about 31-32% (6 choices). The learned models mostly learned to
  choose **"none"** (the forest chose none for 263 of 300 images), which is the safe choice.

**Answer to RQ6:** not with these simple features. The selector is safe (it does not hurt), but it
does not beat the best fixed method. A good topic for future work.

### Extra check: the models on NightCity val (50 images, no enhancement)

SegFormer-B0 20.9%, SegFormer-B2 23.1%, Mask2Former 24.8% (`results/m3_check/summary.csv`). Their
authors report much higher scores on daytime Cityscapes; we could not check that ourselves yet
(Cityscapes access pending), but it shows how big the day-to-night drop is.

## 9. Overall conclusions

1. Simple classical enhancement is **not** a fix for night-time segmentation with a daytime model.
   Most methods change almost nothing; strong ones (HE) clearly hurt.
2. If you enhance, enhance **gently**: mild gamma, low CLAHE clip limit.
3. Gamma + CLAHE gave a **significant +1.7 points** on the strongest model (Mask2Former), so the
   effect depends on the model.
4. Small, safety-critical classes (people, bicycles, signs) are hurt the most.
5. Per-image selection has a real upper bound (+1.2 points), but simple features are not enough to
   reach it.
6. A bigger or better model helps much more than any enhancement.

## 10. Limitations (say these openly)

- Results are on a **300-image subset** of NightCity val, not all 1,299 images, because of time on
  the free GPU.
- **ACDC and Cityscapes** were not available (account approval pending), so **E2** (controlled
  darkness) and the daytime sanity check were not run, and the planned main dataset (ACDC night) was
  replaced by NightCity.
- **E7** (second night dataset, Dark Zurich) was an optional extra and was not run.
- The speed of the methods was measured on the CPU of the Colab machine, not on a car computer.

All the code for E2 and E7 is finished and tested; they only need the data.

## 11. Viva questions and answers

**Why not just retrain the model on night images?**
Retraining needs many labelled night images and strong GPUs. Our question is whether a cheap step
before an existing model is enough. The answer (mostly no) is useful in itself.

**Why did histogram equalization hurt?**
It spreads the brightness over the full range for the whole image. At night that also amplifies
sensor noise, glare around street lights and dark-region compression artefacts, and it changes the
look of the image far from what the model saw in training.

**Why is "change not significant" while the Wilcoxon p-value is small?**
They test different things. The bootstrap interval tests the change in the overall mIoU (computed
from all pixels together). Wilcoxon tests whether per-image changes lean one way. Many images can get
a tiny bit better while the overall mIoU barely moves. We use the bootstrap interval for the
"significant" column because mIoU over the whole set is the main metric.

**What is the oracle?**
For every image it picks, after seeing the true labels, the method that scored best. It cannot be
used in practice; it is the upper limit for any selector.

**Did you tune on the test data?**
No. Parameters (E3) and the selector (E6) used only the train split. All reported numbers are on the
val split.

**Why mIoU and not pixel accuracy?**
Pixel accuracy is dominated by big classes like road and sky. mIoU gives every class equal weight,
so small classes like people count too.

**Why bootstrap confidence intervals?**
With 300 images the result could change with a different sample. The interval shows how much, and it
needs no assumption about the shape of the distribution.

**Is the project a failure because enhancement did not help?**
No. A careful negative result is a valid finding and agrees with published work. We also found when
it can help (gentle settings, a strong model), which classes suffer, the cost in time, and how much
room per-image selection has.

**What would you do next?**
Run E2 and the full val sets once ACDC and Cityscapes access arrives; try learned enhancement
(for example Zero-DCE) or light fine-tuning on night images; give the selector better features (for
example glare and noise maps).

More questions with answers are at the end of every file in `docs/explanations/`.

## 12. Where to find things

| What | Where |
|---|---|
| All result tables and figures | `results/report_assets/` (`RESULTS.md`, `tables/`, `figures/`) |
| Raw per-experiment files | `results/e1_real_night/`, `e3_param_sweep/`, `e4_classwise/`, `e5_speed/`, `e6_selector/` |
| Explanations per module | `docs/explanations/` |
| Experiment details | `docs/EXPERIMENTS.md` |
| Full plan and decisions | `docs/PID.md`, `docs/PROGRESS.md` |
| Run everything on Colab | `notebooks/colab_everything.ipynb` |
| Live demo | `notebooks/colab_demo.ipynb` (Streamlit app with a public link) |
| Code | `src/lowlight/` |

## 13. Suggested slide order for the presentation

1. Problem: segmentation fails at night (show a sample picture with its error map).
2. Idea: cheap enhancement before a frozen model, no retraining.
3. Pipeline diagram (section 3).
4. Data and the train/val rule.
5. Methods (section 5) with one before/after picture.
6. Measuring: mIoU, confidence intervals.
7. E3: "gentler is better" chart (`e3__sweep_gamma_segformer_b0.png`, `e3__sweep_clahe_segformer_b0.png`).
8. E1: main table and the bar charts (`e1__miou_*.png`, `e1__diff_*.png`).
9. E4: class-wise chart (`e4__delta_iou_*.png`).
10. E5: speed table.
11. E6: selector vs oracle (`e6__selector_comparison.png`).
12. Conclusions, limitations, future work.
13. Live demo.
