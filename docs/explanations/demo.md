# The Streamlit demo (`app/streamlit_app.py` and `demo.py`)

## What it does
A web page where you upload a street photo (or pick a sample), choose a model and enhancement
methods, and see side by side: the enhanced images, the predicted masks, the lightness histograms,
the time taken, and (if you upload the ground-truth mask) the mIoU and Dice of each method. With
**auto-select** on, the selector chooses the method and explains why in plain words. A button
downloads everything as a ZIP.

`demo.py` holds the logic (reading uploads, running methods, tables, ZIP); the app file only draws the
page. This split lets the logic be unit-tested, and the page itself is tested with Streamlit's
`AppTest` (it runs the page without a browser).

## How to start it
- **With the real models:** open `notebooks/colab_demo.ipynb` in Colab and run all cells; it prints a
  public link (free Cloudflare quick tunnel). Or, on any computer with PyTorch and the packages from
  `requirements.txt`: `streamlit run app/streamlit_app.py`.
- **Without PyTorch (laptop):** `streamlit run app/streamlit_app.py`, then choose "Test model" in the
  sidebar. The test model labels pixels only by brightness; it shows how the app works, not real results.

## Key idea and analogy
The demo is the "shop window" of the project: the experiments prove the results with numbers, the demo
lets anyone see the effect on a single photo in a few seconds.

## Walkthrough of the important lines

```python
img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
if img is None:
    raise DemoInputError("This file is not an image that can be read. Use a PNG or JPG file.")
```
Bad input never crashes the app: non-images, tiny images, 16-bit, grayscale and RGBA files are
converted or refused with a clear message.

```python
if mask.shape != tuple(original_hw):
    raise DemoInputError("... They must be the same size.")
```
A ground-truth mask must match the uploaded image; it is then shrunk with nearest-neighbour so no new
class values are invented.

```python
@st.cache_resource
def get_model(key): ...
```
The model is loaded once and kept in memory; changing a slider does not reload it.

## Viva questions
1. **Why does the app say to use street photos?** The models only know 19 street classes; on a photo of a
   room every pixel is still forced into "road", "building" and so on.
2. **Why shrink uploads to 1024 pixels?** Speed: segmentation time grows with the number of pixels.
3. **What does auto-select use if no trained selector exists?** The rule-based selector with default
   thresholds.
4. **Can the demo show accuracy?** Only if a ground-truth mask is uploaded (or the sample has one).
