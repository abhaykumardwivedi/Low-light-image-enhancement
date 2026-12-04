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
| RQ2 | On images we darken ourselves, how much is lost and how much can each method recover? | E2 | done (on KITTI) |
| RQ3 | Which parameter values work best (gamma value, CLAHE clip limit and tile size)? | E3 | done |
| RQ4 | Which object classes gain or lose the most? | E4 | done |
| RQ5 | Are the methods fast enough? | E5 | done |
| RQ6 | Can a small per-image "selector" choose the best method for each image? | E6 | done |
| extra | Do the findings hold on a second night dataset? | E7 | done (Dark Zurich) |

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
| **KITTI semantics** | 200 labelled **daytime** street pictures, same 19 classes | E2: we darken them ourselves; daytime reference score |
| **Dark Zurich val** | 50 real night pictures from Zurich, with labels | E7: second night dataset |
| ACDC night, Cityscapes | The datasets first planned | Not used: account approval did not arrive in time |

- **Fixed subset.** Because of time, every NightCity experiment used a fixed, seeded subset of
  **300 images per split** (E2 used all 200 KITTI images for B0 and a fixed 100 for B2; E7 all 50). Seeded means the same 300 images are picked every time, so the run can be repeated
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

### E2: controlled darkness (RQ2), KITTI daytime images darkened by us

We take labelled **daytime** pictures and make them darker in five steps (L0 = original, L4 = very
dark). Darkening is `out = alpha * in^g` (in 0-1) plus camera noise (photon noise and read noise).
The levels were **calibrated** so that L3 and L4 sit around the real brightness of NightCity night
images (mean lightness 0.204; L3 lands at 0.234, L4 at 0.174 after calibration). Because the scene and
the labels stay the same, any drop in mIoU is caused only by the darkness.

mIoU (%) for SegFormer-B0 (200 images) and SegFormer-B2 (100 images):

| Method | B0 L0 | B0 L2 | B0 L3 | B0 L4 | B2 L0 | B2 L2 | B2 L3 | B2 L4 |
|---|---|---|---|---|---|---|---|---|
| none | 65.2 | 47.9 | 40.4 | 30.4 | 66.8 | 54.5 | 44.1 | 35.2 |
| gamma | 66.0 | 47.9 | 41.5 | 31.0 | 66.9 | 55.5 | 44.0 | 35.5 |
| he | 62.8 | 41.7 | 32.0 | 21.9 | 65.1 | 43.7 | 32.6 | 22.9 |
| clahe | 64.7 | 45.8 | 38.7 | 27.3 | 66.6 | 52.7 | 42.0 | 29.6 |
| gamma_clahe | 65.3 | 47.5 | 40.9 | 29.2 | 66.6 | 53.5 | 41.9 | 30.7 |
| adaptive_gamma | 65.2 | 48.0 | 42.0 | 31.4 | 66.8 | 55.5 | 44.0 | 34.8 |

What it means:
1. **Darkness costs a lot:** SegFormer-B0 falls from 65.2% to 30.4% (about 35 points) between L0 and
   L4; B2 from 66.8% to 35.2%.
2. **Enhancement wins back very little of it.** The best gains are small: adaptive gamma +1.6* at
   B0 L3, gamma +1.3* at B2 L1 and +1.0* at B2 L2. At L4 nothing is significantly better than none.
3. **HE is always the worst**, and the loss grows with darkness (B2: -12.3* points at L4). CLAHE
   also loses at every dark level for both models.
4. **Noise is the real enemy (noise test at L3).** With the same darkness but **no noise**, B0 scores
   56.7% instead of 40.4%, so the noise alone costs about 16 points. And without noise,
   enhancement helps clearly: adaptive gamma **+3.9\*** (B0) and **+2.3\*** (B2), gamma +3.1* (B0).
   With noise, the same methods give only +1.6* and 0.0. Brightening cannot remove noise, it
   makes it more visible.

**Answer to RQ2:** darkness causes a large loss (about 30-35 points at L4). Gentle methods recover
1-2 points at most; strong methods make it worse. Brightness alone could be partly fixed, but the
noise that comes with real darkness is what the methods cannot fix.

Charts: `results/report_assets/figures/e2__darkness_segformer_b0.png` (and `_b2`), and
`e2__noise_ablation_segformer_b0_L3.png`.

### E4: which classes gain or lose (RQ4)

Average change in IoU per class over all **48 comparisons**: E1 (3 models x 6 methods on real night
images) and E2 (2 models x 5 methods at L2, L3 and L4):

| Gains most | Change (points) | Loses most | Change (points) |
|---|---|---|---|
| bus | +0.5 | building | -3.6 |
| sidewalk | +0.1 | rider | -3.6 |
| truck | -0.8 | person | -2.5 |
| pole | -0.8 | vegetation | -2.3 |
| car | -1.1 | traffic light | -2.3 |

Averaged over every method (including HE, which loses a lot), **almost every class loses**; only bus
and sidewalk gain slightly. **People and riders** are among the biggest losers, together with traffic
lights and signs (-2.0). A likely reason: enhancement also boosts noise and glare, and small or thin
objects have few pixels, so noise changes their shape more. This matters for safety, because people
and riders are the classes we care about most. Per-comparison charts:
`results/report_assets/figures/e4__delta_iou_*.png`.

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

### E7: a second night dataset (Dark Zurich val, 50 images, SegFormer-B0)

| Method | mIoU (%) | Change vs none |
|---|---|---|
| none | 19.5 | - |
| gamma | 19.8 | +0.3 |
| clahe | 19.8 | +0.3 |
| gamma_clahe | 20.4 | +0.9 |
| adaptive_gamma | 19.1 | -0.4 |

None of the changes is significant. The finding from NightCity holds on a different city and camera:
classical enhancement changes almost nothing on real night images.

### Day vs night check (no enhancement)

| Model | Daytime (KITTI, 200 images) | Night (NightCity val, 50 images) |
|---|---|---|
| SegFormer-B0 | 65.2% | 20.9% |
| SegFormer-B2 | 69.6% | 23.1% |
| Mask2Former | 66.7% | 24.8% |

(`results/m3_check/summary.csv`.) The same models score about **42-47 points** lower at night. This is the
gap that the project tries to close cheaply. It is a comparison across two different datasets, so it
mixes the effect of night with the effect of a different city and camera; E2 measures the effect of
darkness alone.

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
7. Controlled darkening (E2) shows why: the loss from darkness is large (about 30-35 points), and
   most of it comes from **noise**, which brightening cannot remove. Without noise, gentle methods
   gain up to +3.9 points.
8. The result is the same on a second night dataset (E7, Dark Zurich).

## 10. Limitations (say these openly)

- Results are on a **300-image subset** of NightCity val, not all 1,299 images, because of time on
  the free GPU.
- **ACDC and Cityscapes** were not available (account approval did not arrive in time). NightCity
  replaced ACDC as the night dataset, and KITTI (200 images) replaced Cityscapes val in E2. KITTI uses
  the same 19 classes, but it is smaller and from another city.
- E2 darkness is **simulated**; real night also has glare, headlights and colour casts.
- E7 has only 50 images and one model, so it can only show large effects.
- In E2, the first 16 of 72 conditions (SegFormer-B0 at L0, L1 and part of L2) ran on a CPU because
  Colab gave us no GPU at first; the rest ran on the GPU. Same code, settings and images; the
  CPU/GPU difference in results is negligible.
- The speed of the methods was measured on the CPU of the Colab machine, not on a car computer.
- All code for ACDC and Cityscapes is ready; the results can be re-run as soon as access arrives.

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
Run the full val sets and ACDC/Cityscapes once access arrives; add **denoising** before
enhancement, because E2 shows noise is the main problem; try learned enhancement (for example
Zero-DCE) or light fine-tuning on night images; give the selector better features (for example
glare and noise maps).

**How did you darken the images, and why should we trust it?**
`out = alpha * in^g` plus photon (Poisson) and read (Gaussian) noise, with stronger settings at each
level. The levels were calibrated so the darkest two match the real brightness of NightCity night
images. It is a simulation, which is why we report it next to the real-night results (E1, E7), not
instead of them.

**What did the noise test show?**
At the same darkness (L3), removing the noise raised B0 from 40.4% to 56.7%. So most of the loss is
noise, not brightness, and brightening methods cannot remove noise.

More questions with answers are at the end of every file in `docs/explanations/`.

## 12. Where to find things

| What | Where |
|---|---|
| All result tables and figures | `results/report_assets/` (`RESULTS.md`, `tables/`, `figures/`) |
| Raw per-experiment files | `results/e1_real_night/`, `e2_controlled_darkness/`, `e3_param_sweep/`, `e4_classwise/`, `e5_speed/`, `e6_selector/`, `e7_cross_dataset/`, `calibration/` |
| Explanations per module | `docs/explanations/` |
| Experiment details | `docs/EXPERIMENTS.md` |
| Full plan and decisions | `docs/PID.md`, `docs/PROGRESS.md` |
| Run everything on Colab | `notebooks/colab_everything.ipynb` |
| Web app | Live at https://lowlight-image-enhancement.streamlit.app (Streamlit Community Cloud); code in `app/` (pages in `app/views/`); Colab version `notebooks/colab_demo.ipynb` |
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
9. E2: darkness curves and the noise test (`e2__darkness_segformer_b0.png`,
   `e2__noise_ablation_segformer_b0_L3.png`).
10. E4: class-wise chart (`e4__delta_iou_*.png`).
11. E5: speed table.
12. E6: selector vs oracle (`e6__selector_comparison.png`).
13. E7 and the day-vs-night check: the finding holds on Dark Zurich.
14. Conclusions, limitations, future work.
15. Live demo on the public website.
