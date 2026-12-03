"""Batch: process many photos with one setting and download a report (CSV) and all outputs (ZIP)."""

import csv
import io
import time
import zipfile

import cv2
import numpy as np
import streamlit as st
import ui

from lowlight import demo, product
from lowlight.enhance import enhance
from lowlight.viz import colorize, overlay

MAX_FILES = 50  # keeps one run short on a free CPU
# Mask2Former takes about 10-20 s per photo on a free CPU, so its batches are kept small.
MAX_FILES_BY_MODEL = {"mask2former_swin_t": 10}

st.title("Batch processing")
st.caption(
    f"Upload up to {MAX_FILES} street photos. Each one is enhanced, segmented and summarised in "
    "one table that you can download as CSV, together with all the output images."
)

files = st.file_uploader(
    "Street photos (JPG, PNG or WebP)",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)
c1, c2 = st.columns(2)
with c1:
    model_name = st.selectbox("Segmentation model", list(ui.MODELS))
with c2:
    choice = st.selectbox(
        "Enhancement",
        ["automatic (per photo)"] + ui.METHODS,
        help="Automatic lets the selector pick a method for each photo separately.",
    )

if not files:
    st.info("Add some photos to start.")
    ui.footer()
    st.stop()
limit = MAX_FILES_BY_MODEL.get(ui.MODELS[model_name], MAX_FILES)
if len(files) > limit:
    st.warning(
        f"Only the first {limit} photos are processed with this model "
        f"(SegFormer-B0 takes up to {MAX_FILES} at once)."
    )
    files = files[:limit]

if not st.button(f"Process {len(files)} photo(s)", type="primary"):
    ui.footer()
    st.stop()

model = ui.load_model_or_stop(ui.MODELS[model_name])
tuned = ui.tuned_params()
selector = ui.get_selector() if choice.startswith("automatic") else None


def png(img: np.ndarray) -> bytes:
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
    return cv2.imencode(".png", bgr)[1].tobytes()


rows, skipped = [], []
buf = io.BytesIO()
bar = st.progress(0.0, text="Starting...")
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for i, f in enumerate(files):
        bar.progress(i / len(files), text=f"Processing {f.name} ({i + 1} of {len(files)})")
        try:
            img = demo.downscale(demo.decode_image(f.getvalue()))
        except demo.DemoInputError as e:
            skipped.append(f"{f.name}: {e}")
            continue
        t0 = time.perf_counter()
        if selector is not None:
            method, params, _, _ = selector.choose(img)
            params = params or tuned.get(method, {})
        else:
            method, params = choice, tuned.get(choice, {})
        enhanced = enhance(img, method, **params)
        mask = model.predict(enhanced)
        ms = 1000 * (time.perf_counter() - t0)
        rows.append(product.batch_row(f.name, img, enhanced, mask, method, params, ms))
        stem = f"{i + 1:02d}_" + f.name.rsplit(".", 1)[0].replace("/", "_")  # unique folder
        z.writestr(f"{stem}/enhanced.png", png(enhanced))
        z.writestr(f"{stem}/overlay.png", png(overlay(enhanced, mask)))
        z.writestr(f"{stem}/mask_colour.png", png(colorize(mask)))
        z.writestr(f"{stem}/mask_trainids.png", png(mask))
    if rows:
        table = io.StringIO()
        writer = csv.DictWriter(table, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        z.writestr("report.csv", table.getvalue())
bar.progress(1.0, text="Done")

for s in skipped:
    st.warning(f"Skipped {s}")
if not rows:
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Photos processed", len(rows))
m2.metric("Average time per photo", f"{np.mean([r['time (ms)'] for r in rows]):.0f} ms")
m3.metric(
    "Photos with road users",
    sum(r["road users seen"] != "none" for r in rows),
    help="people or vehicles",
)
st.dataframe(rows, width="stretch")

d1, d2 = st.columns(2)
csv_text = io.StringIO()
w = csv.DictWriter(csv_text, fieldnames=list(rows[0]))
w.writeheader()
w.writerows(rows)
d1.download_button("Download report (CSV)", csv_text.getvalue(), "batch_report.csv", "text/csv")
d2.download_button(
    "Download everything (ZIP)",
    buf.getvalue(),
    "batch_outputs.zip",
    "application/zip",
    type="primary",
)
ui.footer()
