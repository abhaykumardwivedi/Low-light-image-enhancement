# `viz.py`: pictures and charts

## What it does
Turns masks and results into pictures:
- `colorize(mask)`: each class gets its standard Cityscapes colour (road purple, car blue, sky light
  blue ...); ignored pixels are black.
- `overlay(img, mask)`: the coloured mask blended over the photo.
- `error_map(pred, gt)`: green = correct pixel, red = wrong pixel, black = ignored.
- `comparison_grid(...)`: one row per method: [enhanced image | predicted mask | error map], with the
  method name and the image's mIoU above each row. The runner saves these for a few sample images.
- `legend()`: the 19 class colours with their names.
- Charts with matplotlib (saved as PNG at 200 dpi and as PDF): bar charts with confidence intervals,
  darkness line charts, heatmaps, the speed scatter and the selector comparison.

## Key idea and analogy
A colourised mask is like a colouring book where every class has a fixed crayon. The error map is
like a teacher's red pen: you see at once *where* the model was wrong (often on dark, small objects).

## Walkthrough of the important lines

```python
_MASK_LUT = np.zeros((256, 3), dtype=np.uint8)
_MASK_LUT[: len(PALETTE)] = PALETTE
return _MASK_LUT[mask]
```
A look-up table with one colour per possible pixel value: indexing it with the whole mask colours
every pixel at once, with no loop.

```python
METHOD_COLORS = {"none": "#000000", "gamma": "#E69F00", ...}
```
Every method keeps the same colour in every chart, chosen from a palette that colour-blind readers
can tell apart.

## Viva questions
1. **Why is "none" drawn as a dashed black line?** It is the baseline every other line is compared to.
2. **Why save charts as PDF as well?** PDF is a vector format: it stays sharp at any zoom in the report.
3. **What does a mostly red error map mean?** The model got most pixels wrong, typically because the
   image is too dark or the scene looks very different from its daytime training images.
